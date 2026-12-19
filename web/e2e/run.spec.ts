import { expect, test } from '@playwright/test';
import type { OverviewBody, RunDetail } from '../src/api/types';
import { fmtInt, previewNumber } from '../src/model/format';
import { data, expectNoHorizontalScroll, open, shot, tabTo } from './support';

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

test('clicking a pane pins the drawer; Follow replay unpins it (snapshot)', async ({ page }) => {
  await open(page, '#/run');
  const p = detail.stages[4];
  await page.locator(`[data-testid="pane"][data-stage="${p.name}"] button`).click();
  await expect(page).toHaveURL(new RegExp(`#/run/${meta.project_run_id}/stage/${p.run_id}/${p.name}$`));
  await expect(page.getByTestId('drawer')).toHaveAttribute('data-stage', p.name);
  await expect(page.getByTestId('drawer')).toBeFocused();
  await page.getByRole('button', { name: 'Follow replay' }).click();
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

test('keyboard: Tab reaches the tabs, then a pane; Enter pins its drawer and focus moves into it', async ({ page }) => {
  await open(page, '#/run');
  await tabTo(page, page.getByRole('link', { name: 'Pipeline run' }));
  const p = detail.stages[3];
  await tabTo(page, page.locator(`[data-testid="pane"][data-stage="${p.name}"] button`), 120);
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(new RegExp(`#/run/${meta.project_run_id}/stage/${p.run_id}/${p.name}$`));
  await expect(page.getByTestId('drawer')).toHaveAttribute('data-stage', p.name);
  await expect(page.getByTestId('drawer')).toBeFocused();
  // Follow replay is reachable from the keyboard and unpins the drawer again
  await tabTo(page, page.getByRole('button', { name: 'Follow replay' }), 200);
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(new RegExp(`#/run/${meta.project_run_id}$`));
});

test('stage 7 drawer: preview numbers at four decimals with the exact value as title, paths break at slashes', async ({ page }, info) => {
  const p = detail.stages.find((s) => s.name === 'stage7-monitoring')!;
  const errors = await open(page, `#/run/${meta.project_run_id}/stage/${p.run_id}/${p.name}`);
  const body = detail.drawers[`${p.run_id}/${p.name}`].preview!;
  const preview = page.getByTestId('drawer-preview');
  await expect(preview).toHaveAttribute('data-kind', 'table');
  const exact = body.rows![0][body.columns!.indexOf('psi')] as number;
  await expect(preview.locator(`td [title="${exact}"]`).first()).toHaveText(previewNumber(exact));
  expect(await preview.locator('tbody').innerText()).not.toMatch(/\d\.\d{5,}/);
  // a JSON cell wraps between whole "key": value pairs
  await expect(preview.locator('td span[title^="{"]').first()).toBeVisible();
  // the drawer's file names stay whole: each path's last part sits on one line
  const split = await page.getByTestId('drawer').evaluate((root) => {
    const broken: string[] = [];
    const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      const text = n.textContent ?? '';
      const prev = n.previousSibling;
      if (!/\.(json|csv|md|parquet|ubj)$/.test(text) || !(prev && prev.nodeName === 'WBR')) continue;
      const range = document.createRange();
      range.selectNodeContents(n);
      const lines = new Set([...range.getClientRects()].map((r) => Math.round(r.top)));
      if (lines.size > 1) broken.push(text);
    }
    return broken;
  });
  expect(split).toEqual([]);
  // the band lines are named, and the bands decision reads as words, not a Python dict
  await expect(page.getByTestId('drawer')).toContainText('warning 0.10');
  await expect(page.getByTestId('drawer')).toContainText('critical 0.20');
  await expect(page.getByTestId('drawer')).not.toContainText("{'warning'");
  await expectNoHorizontalScroll(page);
  await shot(page, info, 'run-stage7-drawer');
  expect(errors).toEqual([]);
});

test.describe('reduced motion', () => {
  test.use({ reducedMotion: 'reduce' });

  test('shows final states at once: counts, pane lines and no running animation', async ({ page }) => {
    const overview = data<OverviewBody>('overview.json');
    await open(page, '#/');
    await expect(page.getByTestId('overview-latest')).toBeVisible();
    expect(await page.locator('[data-counting]').count()).toBe(0);
    await expect(page.getByTestId('overview-latest')).toContainText(fmtInt(overview.latest_scoring!.scored), { timeout: 100 });
    await page.getByRole('link', { name: 'Pipeline run' }).click();
    await expect(page.getByTestId('pane')).toHaveCount(detail.stages.length + (detail.labels?.length ?? 0));
    const running = await page.evaluate(() => document.getAnimations().filter((a) => a.playState === 'running').length);
    expect(running).toBe(0);
    for (const [i, p] of detail.stages.entries()) await expect(page.getByTestId('pane').nth(i)).toHaveAttribute('data-state', p.state);
  });
});

test('the labels strip names its outcomes simulated; a check without an expected value shows only its value', async ({ page }) => {
  await open(page, '#/run');
  if (detail.labels) await expect(page.getByTestId('labels-strip')).toContainText('graded on simulated outcomes');
  await expect(page.locator('main')).not.toContainText(/real outcomes/i);
  const key = Object.keys(detail.drawers).find((k) => detail.drawers[k].checks.some((c) => !c.expected || c.expected === '\u2014'));
  if (!key) return;
  const [runId, stage] = key.split('/');
  await page.goto(`./#/run/${meta.project_run_id}/stage/${runId}/${stage}`);
  await expect(page.getByTestId('drawer')).toHaveAttribute('data-stage', stage);
  await expect(page.getByTestId('drawer')).not.toContainText('(expected \u2014)');
});
