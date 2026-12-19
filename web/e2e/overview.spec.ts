// web/e2e/overview.spec.ts
import { expect, test } from '@playwright/test';
import type { OverviewBody } from '../src/api/types';
import { fmtDec, fmtInt } from '../src/model/format';
import { data, open } from './support';

const body = data<OverviewBody>('overview.json');

test('the overview shows the snapshot numbers', async ({ page }) => {
  await open(page, '#/');
  const s = body.latest_scoring!;
  const latest = page.getByTestId('overview-latest');
  await expect(latest).toContainText(s.as_of_date);
  await expect(latest).toContainText(fmtInt(s.scored));
  await expect(latest).toContainText(`${fmtInt(s.call_list)} customers on the call list`);
  const t = body.results!.model.test!;
  const leak = page.getByTestId('overview-leak');
  await expect(leak).toContainText(fmtDec(t.auc_roc, 3));
  await expect(leak).toContainText(`${fmtInt(body.results!.dataset!.copies_removed)} copies removed`);
  await expect(page.getByTestId('overview-stages').locator('li')).toHaveCount(3 + body.stages.length);
});

test('Run project leads to the run page', async ({ page }) => {
  await open(page, '#/');
  await page.getByRole('link', { name: 'Run project' }).click();
  await expect(page).toHaveURL(/#\/run$/);
});
